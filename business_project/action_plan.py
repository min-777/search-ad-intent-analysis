"""把 25 日模型评分转换为可执行的运营名单。"""
from pathlib import Path
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib

matplotlib.use("Agg")
plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "Arial Unicode MS"]
plt.rcParams["axes.unicode_minus"] = False

from pipeline import add_base_features, TEST_B_PATH

ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "outputs" / "business_project"
SCORE_PATH = OUTPUT / "test_intent_scores.csv"
ACTION_PATH = OUTPUT / "test_intent_action_list.csv"
SUMMARY_PATH = OUTPUT / "high_intent_tier_summary.csv"

scores = pd.read_csv(SCORE_PATH)
test_raw = pd.read_csv(TEST_B_PATH, sep=" ")
test_raw = add_base_features(test_raw)

business_cols = [
    "user_id", "item_id", "shop_id", "item_brand_id", "item_city_id",
    "context_page_id", "hour",
    "item_price_level", "item_sales_level",
    "item_collected_level", "item_pv_level",
    "shop_review_num_level", "shop_review_positive_rate",
    "shop_star_level", "shop_score_service",
    "shop_score_delivery", "shop_score_description",
    "user_star_level",
]

action = scores.merge(
    test_raw[["instance_id"] + business_cols],
    on="instance_id",
    how="left",
    validate="one_to_one",
)

def assign_tier(rank, n_rows):
    """按排名分为优先运营、培育观察和低优先级。"""
    if rank <= int(n_rows * 0.10):
        return "优先运营"
    if rank <= int(n_rows * 0.30):
        return "培育观察"
    return "低优先级"

action["intent_tier"] = action["rank"].map(
    lambda x: assign_tier(x, len(action))
)

def action_rule(row):
    if row["intent_tier"] == "优先运营":
        return "优先广告排序/优惠券A/B测试"
    if row["intent_tier"] == "培育观察":
        return "小流量实验，观察后续转化"
    return "控制补贴，保留自然流量"

action["recommended_action"] = action.apply(action_rule, axis=1)
action = action.sort_values("rank").reset_index(drop=True)
action.to_csv(ACTION_PATH, index=False, encoding="utf-8-sig")

summary = action.groupby("intent_tier").agg(
    samples=("instance_id", "size"),
    avg_score=("calibrated_cvr", "mean") if "calibrated_cvr" in action.columns else ("raw_score", "mean"),
    avg_item_price_level=("item_price_level", "mean"),
    avg_item_sales_level=("item_sales_level", "mean"),
    avg_shop_delivery=("shop_score_delivery", "mean"),
).reset_index()

summary.to_csv(SUMMARY_PATH, index=False, encoding="utf-8-sig")

hour_summary = (
    action[action["intent_tier"] == "优先运营"]
    .groupby("hour")
    .agg(high_intent_count=("instance_id", "size"), avg_score=("calibrated_cvr", "mean"))
    .reset_index()
)
hour_summary.to_csv(OUTPUT / "high_intent_hour_summary.csv", index=False, encoding="utf-8-sig")

plt.figure(figsize=(8, 4))
plt.bar(summary["intent_tier"], summary["samples"])
plt.xlabel("意向分层")
plt.ylabel("样本数")
plt.title("25 日测试集高意向分层")
plt.tight_layout()
plt.savefig(OUTPUT / "high_intent_tiers.png", dpi=160)
plt.close()

print("Action list:", ACTION_PATH)
print(summary.to_string(index=False))
