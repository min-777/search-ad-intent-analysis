
-- 每日成交趋势
SELECT day, samples, conversions, conversion_rate
FROM daily_metrics
ORDER BY day;

-- 不同模型分数十分位的真实成交率
SELECT score_decile, samples, avg_score, conversion_rate
FROM score_deciles
ORDER BY score_decile;

-- 多时间窗口稳定性
SELECT validation_day, ROC_AUC, PR_AUC, Top10_Lift, Top10_Capture
FROM time_window_metrics
ORDER BY validation_day;

-- 随机定向与模型定向的预算收益
SELECT policy, targets, avg_cvr, expected_incremental_conversions,
       incremental_margin, cost, net_value, roi
FROM budget_policy
ORDER BY policy;
