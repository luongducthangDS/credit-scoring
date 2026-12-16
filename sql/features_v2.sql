-- C9: feature v2, MỘT dòng mỗi SK_ID_CURR; CHỈ các feature mới (27 cột), ghép với v1 qua SK_ID_CURR ở C10.
-- Chống rò rỉ: mọi bảng lọc theo mốc ngày nộp hồ sơ (DAYS_* <= 0, MONTHS_BALANCE <= 0); không dùng cột có giá trị sau mốc
-- (DAYS_FIRST_DRAWING/DAYS_TERMINATION... chứa 365243 và ngày tương lai). Window function (OVER) dùng ở 4 chỗ: inst/prev/cc row_number, bureau lag.
WITH i AS (
    SELECT SK_ID_CURR, DAYS_INSTALMENT AS d,
           coalesce(DAYS_ENTRY_PAYMENT > DAYS_INSTALMENT, false) AS late,  -- kỳ chưa có ngày trả không tính là trễ
           DAYS_ENTRY_PAYMENT - DAYS_INSTALMENT AS delay,
           row_number() OVER (PARTITION BY SK_ID_CURR ORDER BY DAYS_INSTALMENT DESC, SK_ID_PREV DESC, NUM_INSTALMENT_NUMBER DESC) AS rn
    FROM installments_payments
    WHERE DAYS_INSTALMENT <= 0 AND (DAYS_ENTRY_PAYMENT IS NULL OR DAYS_ENTRY_PAYMENT <= 0)
),
inst AS (
    SELECT SK_ID_CURR,
           count(*) AS inst2_n,
           count(*) FILTER (WHERE late AND rn <= 5) AS inst2_late_last5,  -- 5 kỳ gần nhất
           count(*) FILTER (WHERE late AND d >= -90)  / nullif(count(*) FILTER (WHERE d >= -90), 0)  AS r3,
           count(*) FILTER (WHERE late AND d >= -360) / nullif(count(*) FILTER (WHERE d >= -360), 0) AS r12,
           max(greatest(delay, 0)) AS inst2_max_days_late
    FROM i GROUP BY SK_ID_CURR
),
p AS (
    SELECT SK_ID_CURR, NAME_CONTRACT_STATUS AS st, AMT_APPLICATION, AMT_CREDIT, DAYS_DECISION,
           row_number() OVER (PARTITION BY SK_ID_CURR ORDER BY DAYS_DECISION DESC, SK_ID_PREV DESC) AS rn
    FROM previous_application WHERE DAYS_DECISION <= 0
),
prev AS (
    SELECT SK_ID_CURR,
           count(*) AS prev_n,
           count(*) FILTER (WHERE st = 'Approved') AS prev_approved_n,
           count(*) FILTER (WHERE st = 'Refused') / count(*)::DOUBLE AS prev_refused_ratio,
           avg(AMT_APPLICATION - AMT_CREDIT) FILTER (WHERE st = 'Approved') AS prev_amt_gap_mean,
           avg(AMT_CREDIT / nullif(AMT_APPLICATION, 0)) FILTER (WHERE st = 'Approved') AS prev_credit_ratio_mean,
           max(CASE WHEN rn = 1 THEN (st = 'Refused')::INTEGER END) AS prev_last_refused,
           max(CASE WHEN rn = 1 THEN -DAYS_DECISION END) AS prev_days_since_last
    FROM p GROUP BY SK_ID_CURR
),
cm AS (  -- gộp các thẻ cùng tháng
    SELECT SK_ID_CURR, MONTHS_BALANCE AS m, sum(AMT_BALANCE) / nullif(sum(AMT_CREDIT_LIMIT_ACTUAL), 0) AS util, max(SK_DPD) AS dpd
    FROM credit_card_balance WHERE MONTHS_BALANCE <= 0 GROUP BY SK_ID_CURR, MONTHS_BALANCE
),
cw AS (
    SELECT *, row_number() OVER (PARTITION BY SK_ID_CURR ORDER BY m DESC) AS rn FROM cm
),
cc AS (
    SELECT SK_ID_CURR,
           count(*) AS cc_n_months,
           avg(util) AS cc_util_mean,
           max(util) AS cc_util_max,
           max(CASE WHEN rn = 1 THEN util END) AS cc_util_last,
           avg(util) FILTER (WHERE rn <= 3) - avg(util) AS cc_util_trend,  -- 3 tháng gần nhất so với cả lịch sử
           max(dpd) AS cc_max_dpd,
           count(*) FILTER (WHERE dpd > 0) AS cc_months_late
    FROM cw GROUP BY SK_ID_CURR
),
bw AS (
    SELECT SK_ID_CURR, SK_ID_BUREAU, AMT_CREDIT_SUM, AMT_CREDIT_SUM_DEBT, CREDIT_DAY_OVERDUE, AMT_CREDIT_SUM_OVERDUE,
           DAYS_CREDIT - lag(DAYS_CREDIT) OVER (PARTITION BY SK_ID_CURR ORDER BY DAYS_CREDIT, SK_ID_BUREAU) AS gap  -- ngày giữa hai khoản vay liên tiếp
    FROM bureau WHERE DAYS_CREDIT <= 0
),
bur AS (
    SELECT SK_ID_CURR,
           count(*) AS bur_n,
           sum(AMT_CREDIT_SUM_DEBT) AS bur_debt_sum,
           sum(AMT_CREDIT_SUM_DEBT) / nullif(sum(AMT_CREDIT_SUM), 0) AS bur_debt_ratio,
           count(*) FILTER (WHERE CREDIT_DAY_OVERDUE > 0) AS bur_overdue_n,
           sum(AMT_CREDIT_SUM_OVERDUE) AS bur_overdue_amt,
           avg(gap) AS bur_gap_mean,
           min(gap) AS bur_gap_min
    FROM bw GROUP BY SK_ID_CURR
)
SELECT a.SK_ID_CURR,
       coalesce(inst2_n, 0) AS inst2_n, coalesce(inst2_late_last5, 0) AS inst2_late_last5,
       r3 AS inst2_late_rate_3m, r12 AS inst2_late_rate_12m, r3 - r12 AS inst2_late_trend, inst2_max_days_late,
       coalesce(prev_n, 0) AS prev_n, coalesce(prev_approved_n, 0) AS prev_approved_n, prev_refused_ratio, prev_amt_gap_mean,
       prev_credit_ratio_mean, prev_last_refused, prev_days_since_last,
       coalesce(cc_n_months, 0) AS cc_n_months, cc_util_mean, cc_util_max, cc_util_last, cc_util_trend, cc_max_dpd,
       coalesce(cc_months_late, 0) AS cc_months_late,
       coalesce(bur_n, 0) AS bur_n, bur_debt_sum, bur_debt_ratio, coalesce(bur_overdue_n, 0) AS bur_overdue_n, bur_overdue_amt,
       bur_gap_mean, bur_gap_min
FROM application_train a
LEFT JOIN inst USING (SK_ID_CURR)
LEFT JOIN prev USING (SK_ID_CURR)
LEFT JOIN cc   USING (SK_ID_CURR)
LEFT JOIN bur  USING (SK_ID_CURR)
ORDER BY a.SK_ID_CURR
