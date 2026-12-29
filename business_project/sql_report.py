"""执行 SQLite 指标查询并生成 Markdown 报告。"""
from pathlib import Path
import sqlite3
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DB = ROOT / "outputs" / "business_project" / "ad_project.db"
OUT = DB.parent / "sql_report.md"

queries = {
    "每日成交趋势": """
        SELECT day, samples, conversions, conversion_rate
        FROM daily_metrics
        ORDER BY day;
    """,
    "模型分数十分位": """
        SELECT score_decile, samples, avg_score, conversion_rate
        FROM score_deciles
        ORDER BY score_decile;
    """,
    "多时间窗口稳定性": """
        SELECT validation_day, ROC_AUC, PR_AUC, Top10_Lift, Top10_Capture
        FROM time_window_metrics
        ORDER BY validation_day;
    """,
    "预算策略对比": """
        SELECT policy, targets, avg_cvr, expected_incremental_conversions,
               incremental_margin, cost, net_value, roi
        FROM budget_policy
        ORDER BY policy;
    """,
}

with sqlite3.connect(DB) as conn:
    content = ["# SQL 指标查询结果\n"]
    for title, sql in queries.items():
        df = pd.read_sql_query(sql, conn)
        content.append(f"## {title}\n")
        content.append("```text")
        content.append(df.to_string(index=False))
        content.append("```")
        content.append("\n")

OUT.write_text("\n".join(content), encoding="utf-8")
print("SQL report:", OUT)
