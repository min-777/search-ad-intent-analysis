"""Streamlit 看板：搜索广告高意向流量与预算分配。"""
from pathlib import Path
import pandas as pd
import numpy as np
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "outputs" / "business_project"

st.set_page_config(
    page_title="搜索广告高意向流量分析",
    page_icon="📊",
    layout="wide",
)

st.title("搜索广告高意向流量识别与预算分配")
st.caption("基于 IJCAI-18 Round 1 数据；24 日为时间外验证，25 日为无标签测试评分。")

metrics = pd.read_csv(OUTPUT / "calibration_metrics.csv")
time_metrics = pd.read_csv(OUTPUT / "time_window_metrics.csv")
topk = pd.read_csv(OUTPUT / "topk_metrics_day24.csv")
deciles = pd.read_csv(OUTPUT / "score_deciles_day24.csv")
validation = pd.read_csv(OUTPUT / "validation_scores_day24.csv")
test_scores = pd.read_csv(OUTPUT / "test_intent_scores.csv")
action_path = OUTPUT / "test_intent_action_list.csv"
action_list = pd.read_csv(action_path) if action_path.exists() else test_scores
daily = pd.read_csv(OUTPUT / "daily_metrics.csv")
shap_importance = pd.read_csv(OUTPUT / "shap_importance.csv")

row = metrics.iloc[0]
col1, col2, col3, col4 = st.columns(4)
col1.metric("ROC-AUC", f"{row['calibrated_ROC_AUC']:.3f}")
col2.metric("PR-AUC", f"{row['calibrated_PR_AUC']:.3f}")
col3.metric("校准后 LogLoss", f"{row['calibrated_LogLoss']:.4f}")
top10 = topk[topk["top_percent"] == 10].iloc[0]
col4.metric("Top 10% 成交率", f"{top10['conversion_rate']:.2%}", f"Lift {top10['lift']:.2f}x")

st.markdown("---")
st.header("1. 业务预算模拟")
st.write(
    "下列结果是基于校准概率和业务假设的情景模拟，不代表真实因果增量。"
    "真实增量需要 A/B 实验验证。"
)

with st.sidebar:
    st.header("预算假设")
    budget = st.slider("总触达预算（元）", 200, 10000, 1000, 100)
    cost_per_target = st.slider("单次触达成本（元）", 0.05, 2.0, 0.20, 0.05)
    gross_margin = st.slider("单次成交毛利（元）", 10, 100, 50, 5)
    uplift = st.slider("相对增量提升假设", 0.01, 0.30, 0.10, 0.01)

n_targets = min(int(budget / cost_per_target), len(validation))
rng = np.random.default_rng(42)
random_idx = rng.choice(len(validation), size=n_targets, replace=False)
model_idx = validation["calibrated_cvr"].nlargest(n_targets).index


def calc(indices):
    selected = validation.loc[indices]
    baseline = selected["calibrated_cvr"].sum()
    incremental = baseline * uplift
    margin = incremental * gross_margin
    cost = len(selected) * cost_per_target
    return {
        "targets": len(selected),
        "avg_cvr": selected["calibrated_cvr"].mean(),
        "incremental_conversions": incremental,
        "incremental_margin": margin,
        "cost": cost,
        "net_value": margin - cost,
        "roi": (margin - cost) / cost if cost else np.nan,
    }

random_result = calc(random_idx)
model_result = calc(model_idx)

p1, p2 = st.columns(2)
with p1:
    st.subheader("随机定向")
    st.metric("预期净收益", f"¥{random_result['net_value']:,.0f}", f"ROI {random_result['roi']:.1%}")
    st.write(f"定向样本：{random_result['targets']:,}")
    st.write(f"平均校准成交率：{random_result['avg_cvr']:.2%}")
    st.write(f"预期增量成交：{random_result['incremental_conversions']:.1f}")

with p2:
    st.subheader("模型定向")
    st.metric("预期净收益", f"¥{model_result['net_value']:,.0f}", f"ROI {model_result['roi']:.1%}")
    st.write(f"定向样本：{model_result['targets']:,}")
    st.write(f"平均校准成交率：{model_result['avg_cvr']:.2%}")
    st.write(f"预期增量成交：{model_result['incremental_conversions']:.1f}")

comparison = pd.DataFrame([
    {"策略": "随机定向", **random_result},
    {"策略": "模型定向", **model_result},
])
st.dataframe(comparison, use_container_width=True)

st.markdown("---")
st.header("2. 模型验证与稳定性")

tab1, tab2, tab3, tab4 = st.tabs([
    "时间窗口", "Top-K 效果", "分数十分位", "可解释性"
])

with tab1:
    st.dataframe(time_metrics, use_container_width=True)
    st.image(str(OUTPUT / "time_window_stability.png"), use_container_width=True)
    st.line_chart(time_metrics.set_index("validation_day")[["ROC_AUC", "PR_AUC", "Top10_Lift"]])

with tab2:
    st.dataframe(topk, use_container_width=True)
    st.bar_chart(topk.set_index("top_percent")[["conversion_rate", "lift"]])

with tab3:
    st.dataframe(deciles, use_container_width=True)
    st.bar_chart(deciles.set_index("score_decile")["conversion_rate"])

with tab4:
    st.image(str(OUTPUT / "calibration_curve.png"), use_container_width=True)
    st.image(str(OUTPUT / "shap_summary.png"), use_container_width=True)
    st.dataframe(shap_importance.head(20), use_container_width=True)

st.markdown("---")
st.header("3. 测试集高意向运营名单")

if "intent_tier" in action_list.columns:
    tier = st.selectbox(
        "选择运营分层",
        ["全部", "优先运营", "培育观察", "低优先级"],
    )
    filtered = action_list if tier == "全部" else action_list[action_list["intent_tier"] == tier]
else:
    filtered = action_list

top_n = st.slider("显示前 N 条", 10, 200, 50, 10)
display_cols = [
    col for col in [
        "rank", "instance_id", "calibrated_cvr", "intent_tier",
        "recommended_action", "hour", "context_page_id",
        "item_price_level", "item_sales_level",
        "shop_star_level", "shop_score_delivery",
    ]
    if col in filtered.columns
]
st.dataframe(filtered[display_cols].head(top_n), use_container_width=True)
st.download_button(
    "下载完整高意向运营名单",
    data=action_list.to_csv(index=False).encode("utf-8-sig"),
    file_name="test_intent_action_list.csv",
    mime="text/csv",
)

st.markdown("---")
st.header("4. 业务结论模板")
st.write(
    f"在假设单次触达成本 {cost_per_target:.2f} 元、单次成交毛利 {gross_margin} 元、"
    f"相对提升 {uplift:.0%} 的情况下，模型定向的预期净收益为 "
    f"{model_result['net_value']:,.0f} 元，随机定向为 {random_result['net_value']:,.0f} 元。"
)
st.warning(
    "以上是情景模拟，不代表真实增量。上线前需要随机分组 A/B 实验，"
    "并监控核销率、退款率、投诉率和每元预算增量成交。"
)
